// SPDX-License-Identifier: AGPL-3.0-only
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_bar0_direct_push.hiph"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"
#include "ops/kernels/vj_ds41_verify_batch_boundary.hpp"

namespace {
namespace b = vjds41batch;
namespace mg = vjhcmega;
namespace bar = vegajet::bar0;
namespace ar = vegajet::vmar;
using Hc = vjds41spec::HcBoundaryArgs;
using U2 = uint32_t __attribute__((ext_vector_type(2)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));
constexpr uint32_t D = b::kDim, H = D * mg::kHc;
#define DEV __device__ __forceinline__

DEV float4 load4(VJGC<float> p) {
    return __builtin_bit_cast(float4, __builtin_nontemporal_load(reinterpret_cast<VJGC<U4>>(p)));
}
template <int S> DEV int xor32(int x) { return __builtin_amdgcn_ds_swizzle(x, (S << 10) | 31); }
template <int S> DEV float xor32(float x) { return __int_as_float(xor32<S>(__float_as_int(x))); }
DEV float sum32(float x) {
    x += xor32<16>(x); x += xor32<8>(x); x += xor32<4>(x); x += xor32<2>(x);
    return x + xor32<1>(x);
}
DEV float widen(uint16_t h) {
    const uint32_t bits = h;
    if ((bits & 0x7fffu) > 0x7c00u)
        return vjf::as_f32(((bits & 0x8000u) << 16u) | 0x7f800000u | ((bits & 0x3ffu) << 13u));
    return __half2float(__ushort_as_half(h));
}
DEV float rd(VJGC<float> p) { return __builtin_nontemporal_load(p); }

// A spatial WG owns its 128 columns in EVERY token before releasing one UC flag.
// The dedicated RX region is not aliased by the neighboring scalar or k7 collectives.
DEV bool reduce_and_post(const Hc& a, uint32_t M, uint32_t tid, uint32_t tile) {
    __shared__ ar::ArTileDesc desc;
    if (tid == 0) {
        desc.n = b::kTp;
        desc.me = a.me;
        desc.epoch = a.epoch;
        desc.rows = M * D;
        desc.tile_rows = M * b::kTile;
        desc.reserved[1] = 0;
        desc.flag = a.flag;
        #pragma unroll
        for (uint32_t r = 0; r < b::kTp; ++r) {
            desc.peer_rx[r] = a.peer_rx[r];
            desc.peer_flag[r] = a.peer_flag[r];
        }
    }
    __syncthreads();
    const uint32_t col0 = tile * b::kTile;
    #pragma nounroll
    for (uint32_t p = tid; p < M * (b::kTile / 2); p += b::kThreads) {
        const uint32_t elem = (p / (b::kTile / 2)) * D + col0 + 2 * (p % (b::kTile / 2));
        const U2 u = __builtin_nontemporal_load(vjgc<U2>(a.partial + 4ull * elem));
        bar::push_pair_3(desc, elem, vjf::as_f32(u[0]), vjf::as_f32(u[1]));
    }
    // publish_and_wait: drain_own_stores(); __syncthreads(); leader system fence + UC
    // flag publication, then leader_wait<true> (timeout with real IoBlock status).
    if (!bar::publish_and_wait<true>(desc, tile, tid, reinterpret_cast<uint32_t*>(vjg<uint32_t>(a.status)))) return false;

    if (tid < b::kTile) {
        const uint32_t col = col0 + tid;
        const uint32_t pitch = M * D / 2;
        const auto rx = vjgc<uint32_t>(a.rx) + (a.epoch & 1u) * b::kTp * pitch;
        #pragma nounroll
        for (uint32_t m = 0; m < M; ++m) {
            float f = 0.0f;
            #pragma unroll
            for (uint32_t r = 0; r < b::kTp; ++r) {
                const uint32_t w = __builtin_nontemporal_load(rx + r * pitch + (m * D + col) / 2);
                f += widen(static_cast<uint16_t>(w >> (16u * (tid & 1u))));
            }
            const auto hc = vjg<float>(a.hc) + m * H + col;
            const auto comb = vjgc<float>(a.ar_comb) + m * 16;
            const auto post = vjgc<float>(a.ar_post) + m * 4;
            const float q0 = rd(hc), q1 = rd(hc+D), q2 = rd(hc+2*D), q3 = rd(hc+3*D);
            #pragma nounroll
            for (uint32_t k = 0; k < 4; ++k) {
                float acc = 0.0f;
                acc += comb[k] * q0;
                acc += comb[4+k] * q1;
                acc += comb[8+k] * q2;
                acc += comb[12+k] * q3;
                __builtin_nontemporal_store(post[k] * f + acc, hc + k * D);
            }
        }
    }
    return true;
}

// Exactly 40 workgroups (one per tile, no extra waiters), at most one WG per
// CU needed on a 60-CU MI50. Release only after all rows on this rank are
// updated; all subsequent loads of H bypass stale vector cache lines.
DEV bool grid_join(const Hc& a, bool ok, uint32_t tid) {
    __shared__ uint32_t success;
    bar::drain_own_stores();
    __syncthreads();
    if (tid == 0) {
        const auto count = vjg<uint32_t>(a.scratch + offsetof(b::Scratch, writers));
        const auto sense = vjg<uint32_t>(a.scratch + offsetof(b::Scratch, ready));
        __threadfence();
        if (atomicAdd(count, 1u) == b::kTiles - 1) {
            atomicExch(count, 0u);
            __threadfence();
            atomicExch(sense, a.epoch);
        } else {
            const uint64_t start = ar::ar_clock();
            #pragma nounroll
            for (uint32_t spin = 0; bar::load_poll_word<true>(reinterpret_cast<uint64_t>(sense)) != a.epoch; ++spin) {
                if (ar::ar_clock() - start >= bar::kTimeoutTicks ||
                    bar::spin_abort<true>(reinterpret_cast<const uint32_t*>(a.status), spin)) {
                    ar::ar_note_site(reinterpret_cast<uint32_t*>(vjg<uint32_t>(a.status)), ar::kSiteGridBarrier, 0xffu, a.epoch);
                    ok = false;
                    break;
                }
                ar::ar_pause();
            }
        }
        success = ok && !(bar::load_poll_word<true>(a.status) & 3u);
    }
    __syncthreads();
    return success != 0;
}

template <bool Row, uint32_t J>
DEV float gather(float v) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), mg::kGather<Row, J>));
}
template <bool Row>
DEV float axis_sum(float v) {
    return ((gather<Row,0>(v) + gather<Row,1>(v)) + gather<Row,2>(v)) + gather<Row,3>(v);
}
DEV void sinkhorn(const Hc& a, const b::RowScratch __attribute__((address_space(1)))* row, uint32_t m, uint32_t lane) {
    const auto sc = vjgc<float>(a.hc_scale), base = vjgc<float>(a.hc_base);
    const float inv = 1.0f / sqrtf(rd(&row->x2) / H + a.norm_eps);
    if (lane < 4u) {
        const float pre = rd(&row->dot[lane]) * inv;
        const float post = rd(&row->dot[4+lane]) * inv;
        vjg<float>(a.pre_out)[m*4+lane] = vj_ds41::sigmoidf(pre * sc[0] + base[lane]) + a.hc_eps;
        vjg<float>(a.post_out)[m*4+lane] = 2.0f * vj_ds41::sigmoidf(post * sc[1] + base[4+lane]);
    }
    const uint32_t j = lane & 15u;
    const float x = rd(&row->dot[8+j]) * inv;
    float c = x * sc[2] + base[8+j];
    const float m0 = gather<true,0>(c), m1 = gather<true,1>(c), m2 = gather<true,2>(c), m3 = gather<true,3>(c);
    float mx = m1 > m0 ? m1 : m0;
    mx = m2 > mx ? m2 : mx;
    mx = m3 > mx ? m3 : mx;
    const float e = expf(c - mx);
    c = e / axis_sum<true>(e) + a.hc_eps;
    c /= axis_sum<false>(c) + a.hc_eps;
    #pragma nounroll
    for (uint32_t it = 1; it < mg::kIters; ++it) {
        c /= axis_sum<true>(c) + a.hc_eps;
        c /= axis_sum<false>(c) + a.hc_eps;
    }
    if (lane < 16) vjg<float>(a.comb_out)[m*16+j] = c;
}

DEV float ordered(const float* p) { return mg::ordered8(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]); }

// One full WG per mix row instead of Mega's two half-WGs; the logical lanes,
// four FMA chains, wave32 tree and ordered eight partials are unchanged.
DEV void mix(const Hc& a, uint32_t m, uint32_t r, uint32_t tid) {
    __shared__ float dots[8], squares[8];
    __shared__ uint32_t won;
    const auto hp = vjgc<float>(a.hc) + m * H + tid * 4;
    const auto wp = vjgc<float>(a.hc_fn) + r * H + tid * 4;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0, q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    #pragma nounroll
    for (uint32_t i = 0; i < H; i += b::kThreads * 4) {
        const float4 x = load4(hp + i), w = load4(wp + i);
        d0 = fmaf(x.x,w.x,d0); d1 = fmaf(x.y,w.y,d1); d2 = fmaf(x.z,w.z,d2); d3 = fmaf(x.w,w.w,d3);
        if (r == 0) {
            q0 = fmaf(x.x,x.x,q0); q1 = fmaf(x.y,x.y,q1); q2 = fmaf(x.z,x.z,q2); q3 = fmaf(x.w,x.w,q3);
        }
    }
    const float d = sum32((d0 + d1) + (d2 + d3));
    const float q = sum32((q0 + q1) + (q2 + q3));
    if ((tid & 31u) == 0) { dots[tid/32] = d; squares[tid/32] = q; }
    __syncthreads();
    const auto row = vjg<b::RowScratch>(a.scratch + offsetof(b::Scratch, row)) + m;
    if (tid == 0u) {
        __builtin_nontemporal_store(ordered(dots), &row->dot[r]);
        if (r == 0u) __builtin_nontemporal_store(ordered(squares), &row->x2);
        bar::drain_own_stores();
        __threadfence();
        won = atomicAdd(&row->arrived, 1u) == mg::kMix - 1;
    }
    __syncthreads();
    if (won) {
        if (tid < 32u) sinkhorn(a, row, m, tid);
        if (tid == 0u) atomicExch(&row->arrived, 0u);
    }
    // Keep the next iteration from reusing LDS before every wave read `won`.
    __syncthreads();
}

DEV float collapse_value(float4 p, float x0, float x1, float x2, float x3) {
    return vjf::hc_verify_collapse(p.x,p.y,p.z,p.w,x0,x1,x2,x3);
}
struct Q8_1 { int8_t qs[32]; uint16_t d, s; };
static_assert(sizeof(Q8_1) == 36);

DEV void collapse(const Hc& a, uint32_t m, uint32_t tid) {
    __shared__ float red[8], inv;
    const auto hp = vjgc<float>(a.hc) + m * H;
    const float4 p = load4(vjgc<float>(a.pre_in) + m*4);
    float q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    #pragma nounroll
    for (uint32_t i = 0; i < D; i += b::kThreads*4) {
        const uint32_t c = tid*4 + i;
        const float4 x0 = load4(hp+c), x1 = load4(hp+c+D), x2 = load4(hp+c+2*D), x3 = load4(hp+c+3*D);
        const float y0 = collapse_value(p,x0.x,x1.x,x2.x,x3.x);
        const float y1 = collapse_value(p,x0.y,x1.y,x2.y,x3.y);
        const float y2 = collapse_value(p,x0.z,x1.z,x2.z,x3.z);
        const float y3 = collapse_value(p,x0.w,x1.w,x2.w,x3.w);
        q0 = fmaf(y0,y0,q0); q1 = fmaf(y1,y1,q1); q2 = fmaf(y2,y2,q2); q3 = fmaf(y3,y3,q3);
    }
    const float q = sum32((q0+q1)+(q2+q3));
    const uint32_t lane = tid & 31u, wave = tid / 32u;
    if (!lane) red[wave] = q;
    __syncthreads();
    if (!tid) inv = 1.0f / sqrtf(ordered(red) / D + a.norm_eps);
    __syncthreads();
    const float iv = inv;
    // Recompute the collapse rather than use Mega's 20 KiB LDS staging. With
    // absorbed gamma quantize before applying the uniform RMS scale, as in Mega.
    #pragma nounroll
    for (uint32_t blk = wave; blk < D/32; blk += 8u) {
        const uint32_t c = blk*32 + lane;
        float raw = collapse_value(p,rd(hp+c),rd(hp+c+D),rd(hp+c+2*D),rd(hp+c+3*D));
        float y = raw * iv;
        if (a.norm_w) raw = y = y * vjgc<float>(a.norm_w)[c];
        if (a.y) vjg<float>(a.y)[m*D+c] = y;
        if (a.ybf16) vjg<uint16_t>(a.ybf16)[m*D+c] = vjf::f2bf(y);
        if (a.yq8 || a.yq1) {
            float amax = fabsf(raw);
            amax = fmaxf(amax, xor32<16>(amax)); amax = fmaxf(amax, xor32<8>(amax));
            amax = fmaxf(amax, xor32<4>(amax)); amax = fmaxf(amax, xor32<2>(amax));
            amax = fmaxf(amax, xor32<1>(amax));
            const float d0 = vjf::q8_scale(amax), d = a.norm_w ? d0 : d0 * iv;
            const int8_t code = vjf::q8_code(raw, amax);
            if (a.yq8) vjg<int8_t>(a.yq8)[m*D+c] = code;
            if (a.yq8s && !lane) vjg<float>(a.yq8s)[m*(D/32)+blk] = d;
            if (a.yq1) {
                const auto o = vjg<Q8_1>(a.yq1) + m*(D/32)+blk;
                o->qs[lane] = code;
                int32_t sum = code;
                sum += xor32<16>(sum); sum += xor32<8>(sum); sum += xor32<4>(sum); sum += xor32<2>(sum);
                sum += xor32<1>(sum);
                if (!lane) { o->d = vjf::f2h(d); o->s = vjf::f2h(d * static_cast<float>(sum)); }
            }
        }
    }
    __syncthreads();
}
#undef DEV
} // namespace

extern "C" __global__ __launch_bounds__(b::kThreads, 6)
void vj_ds41_verify_hc_boundary_m(const b::HcBoundaryMArgs args) {
    const auto& a = args.hc;
    const uint32_t tid = threadIdx.x, tile = blockIdx.x, M = args.M;
    if (!a.status) return;
    if (M < b::kMinM || M > b::kMaxM || a.dim != D || a.tile_rows != b::kTile || a.nranks != b::kTp ||
        a.me >= b::kTp || !a.epoch || a.iters != mg::kIters || gridDim.x != b::kTiles || gridDim.y != 1 ||
        !a.scratch || (a.flags & ~15u)) {
        if (!tid) atomicOr(vjg<uint32_t>(a.status), 1u);
        return;
    }
    const bool ok = reduce_and_post(a, M, tid, tile);
    if (!grid_join(a, ok, tid)) return;
    if (tile < mg::kMix) {
        for (uint32_t m = 0; m < M; ++m) mix(a, m, tile, tid);
    } else if (tile == mg::kMix && a.flags) {
        for (uint32_t m = 0; m < M; ++m) collapse(a, m, tid);
    }
}
