// SPDX-License-Identifier: AGPL-3.0-only
// One global row table, including the complete active runs. Routing uses
// independent top-k and plan grids so all rows share the expert item list.
#define VJ_GEMV_ROWS 2
#include "ops/kernels/m5n/vj_m5n_lanes_rows.hiph"
#include "ops/kernels/m5n/vj_m5n_overlap_m_body.hiph"
#include "ops/kernels/vj_m5n_gdp_stage.hiph"

#if M5N_WIDE_PART == 1
namespace vjm5ngdp {
// Precompute q,k,v once per head instead of repeating convolution in each
// of four recurrence groups. The first 4 floats per row/head in a.rec
// stay reserved for gates. Together these use 708 of 720 available floats.
VJ_GDP_DEV void conv_large(const GdpKA& a, uint32_t first, uint32_t h) {
    VJ_GDP_SHARED float y[kConv], scratch[8];
    const uint32_t tid = threadIdx.x, ch = a.nh * kConv;
    float* ring = VJ_GLOBAL_PTR(float, a.conv_ring);
    const float4* w = VJ_GLOBAL_PTR(const float4, a.conv_w);
    for (uint32_t t=0; t<a.m; ++t) {
        const uint32_t pos = a.pos + t;
        const float* u = VJ_GLOBAL_PTR(const float,a.proj) + uint64_t(t+first)*a.proj_stride;
#pragma unroll 1
        for (uint32_t i=tid; i<kConv; i+=256u) {
            const uint32_t c=channel(a.nh,h,__builtin_amdgcn_readfirstlane(i&~63u))+(i&63u);
            const auto past=[&](uint32_t d) {
                if (t >= d) return VJ_GLOBAL_PTR(const float,a.proj)[uint64_t(first+t-d)*a.proj_stride+c];
                return pos>=d ? ring[uint64_t((pos-d)&7u)*ch+c] : 0.0f;
            };
            const float4 wc=w[c];
            const float now=u[c];
            float acc=wc.w*now;
            acc=fmaf(wc.z,past(1),acc);
            acc=fmaf(wc.y,past(2),acc);
            acc=fmaf(wc.x,past(3),acc);
            y[i] = acc*sigm(acc);
            ring[uint64_t(pos&7u)*ch+c] = now;
        }
        __syncthreads();
        l2_norm(tid,y,scratch);
        __syncthreads();
        float* norm = VJ_GLOBAL_PTR(float,a.rec) + kLaneMaxRows*a.nh*4u + ((first+t)*a.nh+h)*kConv;
        for (uint32_t i=tid; i<kConv; i+=256u) norm[i]=y[i];
        __syncthreads();
    }
}

VJ_GDP_DEV void recurrence_large(const GdpKA& a, uint32_t first, uint32_t h, uint32_t q, bool final_only) {
    VJ_GDP_SHARED float y[kConv], ab[4];
    const uint32_t tid=threadIdx.x, r=q*16u+(tid>>4), c0=(tid&15u)*8u;
    float s[8];
    load_state<2u>(a,h,s,r*128u+c0);
    for (uint32_t t=0; t<a.m; ++t) {
        const uint32_t row=first+t, head=row*a.nh+h;
        const float* norm=VJ_GLOBAL_PTR(const float,a.rec)+kLaneMaxRows*a.nh*4u+head*kConv;
        for (uint32_t i=tid; i<kConv; i+=256u) y[i]=norm[i];
        if (tid<4u) ab[tid]=VJ_GLOBAL_PTR(const float,a.rec)[head*4u+tid];
        __syncthreads();
        const float z=VJ_GLOBAL_PTR(const float,a.proj)[row*a.proj_stride+a.nh*kConv+h*64u+r];
        const float o=recur<2u>(s,y,decay_of(a,h,ab[0]),sigm(ab[1]),sigm(ab[2]),sigm(ab[3]),r,c0);
        if (!final_only || t+1==a.m) store_state<2u>(a,r*128u+c0,h,a.pos+t+1u,s);
        if (!c0) VJ_GLOBAL_PTR(float,a.out)[row*a.out_stride+h*64u+r]=o*(z*sigm(z));
        __syncthreads();
    }
}
}

extern "C" __global__ __launch_bounds__(256,6) void vj_m5n_recur_lanes_large(const Stage1LanesKA) {
    const auto* k=VJ_KERNARG(Stage1LanesKA);
    const LaneRows& rows=*(const LaneRows*)&k->rows;
    GdpKA a=*(const GdpKA*)&k->s.gdp;
    const uint32_t g=blockIdx.x, run=rows.run[g/(a.nh*4u)], first=run&255u;
    const RowAt r=row_at(rows,first);
    a.pos=r.pos;
    a.m=run>>8;
    a.s_ring+=uint64_t(r.lane)*(8u*a.nh*64u*128u*4u);
    vjm5ngdp::recurrence_large(a,first,g%a.nh,g/a.nh%4u,k->s.gdp.pos==~0u);
}

extern "C" __global__ __launch_bounds__(256,6) void vj_m5n_stage1_lanes_large(const Stage1LanesKA) {
    const auto* k = VJ_KERNARG(Stage1LanesKA);
    const LaneRows& rows = *(const LaneRows*)&k->rows;
    uint32_t g = blockIdx.x;
    if (g < k->s.gdp_wgs) {
        GdpKA a=*(const GdpKA*)&k->s.gdp;
        const uint32_t run=rows.run[g/a.nh], first=run&255u;
        const RowAt r=row_at(rows,first);
        a.pos=r.pos;
        a.m=run>>8;
        a.conv_ring+=uint64_t(r.lane)*(8u*a.nh*704u*4u);
        return vjm5ngdp::conv_large(a,first,g%a.nh);
    }
    g -= k->s.gdp_wgs;
    if (g < k->s.ln_wgs) return layernorm_wg(*(const m5n::LayerNormArgs*)&k->s.ln, make_uint3(g, 0u, 0u));
    g -= k->s.ln_wgs;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    uint32_t w = g * 4u + wave;
    if (w < k->s.moe_waves) return quant_wg(*(const m5n::QuantArgs*)&k->s.quant, make_uint3(w % 12u, w / 12u, 0u));
    w -= k->s.moe_waves;
    if (w >= k->s.attn_waves) return;
    const uint32_t kv = 4u * k->s.ln_wgs;  // attention blocks: one layernorm group per row
    if (w < kv) {
        m5n::KvAppendArgs a = *(const m5n::KvAppendArgs*)&k->s.kv;
        const RowAt r = row_at(rows, w >> 2);
        a.pos = r.lane * rows.lane_rows + r.pos - (w >> 2);
        return kv_append_wg(a, make_uint3(w & 3u, w >> 2, 0u));
    }
    attn_q_wg(*(const m5n::AttnQArgs*)&k->s.q, make_uint3((w - kv) & 1u, (w - kv) >> 1, 0u));
}

#elif M5N_WIDE_PART == 2
extern "C" __global__ __launch_bounds__(256, 6) void vj_m5n_stage2_lanes_large(const Stage2LanesKA) {
    const auto* k = VJ_KERNARG(Stage2LanesKA);
    const uint32_t g = blockIdx.x;
    if (g < k->s.prep_wgs) {
        m5n::IdxPrepArgs a = *(const m5n::IdxPrepArgs*)&k->s.prep;
        const RowAt r = row_at(*(const LaneRows*)&k->rows, g);
        a.pos = r.lane * k->rows.lane_rows + r.pos - g;
        return idx_prep_wg(a, make_uint3(g, 0u, 0u));
    }
    const uint32_t w = g - k->s.prep_wgs;
    fastm::moe_up_m(*(const m5n::UpArgs*)&k->s.up, make_uint3(w % k->s.items, w / k->s.items, 0u));
}
#elif M5N_WIDE_PART == 3
extern "C" __global__ __launch_bounds__(64) void vj_m5n_idx_score_lanes(const IdxScoreLanesKA) {
    const auto* k = VJ_KERNARG(IdxScoreLanesKA);
    m5n::IdxScoreArgs a = *(const m5n::IdxScoreArgs*)&k->a;
    const RowAt r = row_at(*(const LaneRows*)&k->rows, blockIdx.x);
    a.ikey += size_t(r.lane) * k->rows.lane_rows * m5n::kIkeyRow;
    if(a.pos==1) {
        a.iq+=size_t(blockIdx.x)*kIdxHeads*kIqueryRow;
        a.iw+=size_t(blockIdx.x)*kIdxHeads;
    }
    a.pos = r.pos - blockIdx.x;
    idx_score_wg(a, make_uint3(blockIdx.x, blockIdx.y, 0u));
}
extern "C" __global__ __launch_bounds__(256) void vj_m5n_idx_select_lanes(const IdxSelectLanesKA) {
    const auto* k = VJ_KERNARG(IdxSelectLanesKA);
    m5n::IdxSelectArgs a = *(const m5n::IdxSelectArgs*)&k->a;
    a.pos = row_at(*(const LaneRows*)&k->rows, blockIdx.x).pos - blockIdx.x;
    idx_select_wg(a, make_uint3(blockIdx.x, 0u, 0u));
}
#elif M5N_WIDE_PART == 4
template <bool OwnLds = true, uint32_t Keys = 6u>
__device__ __forceinline__ void attn_chunk_wide(const AttnChunkArgs& a, const uint3 b, float* partial, const uint8_t* v4) {  // grid (M, nchunk), block 256
    __shared__ uint4 lq[kMaxLocalHeads * 16];
    __shared__ float lqs[kMaxLocalHeads * 2];
    __shared__ float ls[kChunk * kMaxLocalHeads];  // scores, then probabilities
    __shared__ float lm[kMaxLocalHeads], lsum[kMaxLocalHeads];
    __shared__ float lo4_static[OwnLds ? kChunkPartial : 1u];  // per-wave partial outputs
    float* const lo4 = OwnLds ? lo4_static : partial;
    const uint32_t t = b.x, c = b.y, tid = threadIdx.x, l = M5N_LANE, wave = tid >> 6;
    const uint32_t vis = a.pos + t + 1u, nsel = vis < a.topk ? vis : a.topk;
    const bool dense = vis <= a.topk;
    const uint32_t first = c * kChunk, cnt = nsel > first ? (nsel - first < kChunk ? nsel - first : kChunk) : 0u;
    if (!cnt) return;  // vj_m5n_attn_merge only reads the chunks that hold keys
    const uint32_t nh = a.nh;
    float* stat = a.stat + (size_t(t) * a.nchunk + c) * nh * 2u;
    for (uint32_t i = tid; i < nh * 16u; i += 256u) {
        const uint8_t* qr = a.q + (size_t(t) * nh + (i >> 4)) * kQRow;
        lq[i] = load_u4(qr, i & 15u);
    }
    if (tid < nh * 2u)
        lqs[tid] = reinterpret_cast<const float*>(a.q + (size_t(t) * nh + (tid >> 1)) * kQRow + 256u)[tid & 1u];
    __syncthreads();
    // Scores: thread = key.
    if (tid < cnt) {
        const uint32_t pos = dense ? first + tid : a.sel[size_t(t >> b.z) * kAttnTopk + first + tid];
        const uint8_t* row = a.kv + size_t(pos) * kKvRow;
        const float ks0 = reinterpret_cast<const float*>(row + kKScaleOffset)[0], ks1 = reinterpret_cast<const float*>(row + kKScaleOffset)[1];
        int d0[kMaxLocalHeads], d1[kMaxLocalHeads];
#pragma unroll
        for (uint32_t h = 0; h < kMaxLocalHeads; ++h) d0[h] = d1[h] = 0;
#pragma unroll 1
        for (uint32_t jj = 0; jj < 8u; jj += 1u) {  // two loads in flight
            uint4 k0[1], k1[1];
#pragma unroll
            for (uint32_t j = 0; j < 1u; ++j) {
                k0[j] = load_u4(row, jj + j);
                k1[j] = load_u4(row, 8u + jj + j);
            }
#pragma unroll
            for (uint32_t h = 0; h < kMaxLocalHeads; ++h) {
                if (h >= nh) continue;
#pragma unroll
                for (uint32_t j = 0; j < 1u; ++j) {
                    const uint4 q0 = lq[h * 16u + jj + j], q1 = lq[h * 16u + 8u + jj + j];
                    d0[h] = sdot4(k0[j].w, q0.w, sdot4(k0[j].z, q0.z, sdot4(k0[j].y, q0.y, sdot4(k0[j].x, q0.x, d0[h]))));
                    d1[h] = sdot4(k1[j].w, q1.w, sdot4(k1[j].z, q1.z, sdot4(k1[j].y, q1.y, sdot4(k1[j].x, q1.x, d1[h]))));
                }
            }
        }
#pragma unroll
        for (uint32_t h = 0; h < kMaxLocalHeads; ++h)
            if (h < nh)
                ls[tid * kMaxLocalHeads + h] =
                    (float(d0[h]) * (lqs[h * 2u] * ks0) + float(d1[h]) * (lqs[h * 2u + 1u] * ks1)) * 0.0625f;
    }
    __syncthreads();
    __shared__ float wr[4 * kMaxLocalHeads];
    for (uint32_t h = 0; h < nh; ++h) {  // thread = key: wave reduction, then the two key waves
        float m = tid < cnt ? ls[tid * kMaxLocalHeads + h] : -3.4e38f;
        for (uint32_t o = 32; o; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
        if (l == 0u) wr[wave * kMaxLocalHeads + h] = m;
    }
    __syncthreads();
    if (tid < nh) lm[tid] = fmaxf(fmaxf(wr[tid], wr[kMaxLocalHeads + tid]), fmaxf(wr[2 * kMaxLocalHeads + tid], wr[3 * kMaxLocalHeads + tid]));
    __syncthreads();
    for (uint32_t h = 0; h < nh; ++h) {
        const float p = tid < cnt ? expf(ls[tid * kMaxLocalHeads + h] - lm[h]) : 0.0f;
        if (tid < cnt) ls[tid * kMaxLocalHeads + h] = p;
        float v = p;
        for (uint32_t o = 32; o; o >>= 1) v += __shfl_xor(v, o, 64);
        if (l == 0u) wr[wave * kMaxLocalHeads + h] = v;
    }
    __syncthreads();
    if (tid < nh) lsum[tid] = (wr[tid] + wr[kMaxLocalHeads + tid]) + (wr[2 * kMaxLocalHeads + tid] + wr[3 * kMaxLocalHeads + tid]);
    __syncthreads();
    // Values: lane = four output dims, each wave a quarter of the chunk's keys.
#pragma unroll 1
    for (uint32_t head = 0; head < nh; head += 3u) {
        float acc[3][4];
#pragma unroll
        for (uint32_t h = 0; h < 3u; ++h)
#pragma unroll
            for (uint32_t d = 0; d < 4; ++d) acc[h][d] = 0.0f;
#pragma unroll 1
        for (uint32_t base = wave; base < cnt; base += 4u * Keys) {  // keys s = base, base+4, .. in flight
            uint32_t v[Keys];
            float vs[Keys];
#pragma unroll
            for (uint32_t i = 0; i < Keys; ++i) {
                const uint32_t s = base + 4u * i < cnt ? base + 4u * i : base;
                const uint32_t pos = dense ? first + s : a.sel[size_t(t >> b.z) * kAttnTopk + first + s];
                const uint8_t* row = a.kv + size_t(pos) * kKvRow;
#ifdef M5N_SPARSE_V
                // Local chunk probabilities upper-bound global probabilities.
                bool live=false;
                for(uint32_t h=head;h<head+3 && h<nh;++h)
                    live |= ls[s*kMaxLocalHeads+h] >= 1.e-6f*lsum[h];
                if(!live) { v[i]=0; vs[i]=0; continue; }
#endif
#ifdef M5N_V4
                if(pos<249984) {
                    const uint8_t* p=v4+size_t(pos)*136;
                    const uint32_t x=reinterpret_cast<const uint16_t*>(p)[l];
                    uint32_t y=0;
#pragma unroll
                    for (int d=0;d<4;++d) y|=(((x>>(4*d)&15u)-8u)&255u)<<(8*d);
                    v[i]=y;
                    vs[i]=reinterpret_cast<const float*>(p+128)[l>>5];
                    continue;
                }
#endif
                v[i] = load_value4(row, l);
                vs[i] = reinterpret_cast<const float*>(row + kVScaleOffset)[l >> 5];
            }
#pragma unroll
            for (uint32_t i = 0; i < Keys; ++i) {
                const uint32_t s = base + 4u * i;
                if (s >= cnt) continue;
                float x[4];
#pragma unroll
                for (uint32_t d = 0; d < 4; ++d) x[d] = float(int8_t(v[i] >> (8u * d))) * vs[i];
#pragma unroll
                for (uint32_t h = 0; h < 3u; ++h) {
                    if constexpr (!OwnLds)  // a branch per head: its weight is loaded where it is used
                        if (head+h >= nh) break;
                    const float p = head+h < nh ? ls[s * kMaxLocalHeads + head + h] : 0.0f;
#pragma unroll
                    for (uint32_t d = 0; d < 4; ++d) acc[h][d] += p * x[d];
                }
            }
        }
#pragma unroll
        for (uint32_t h = 0; h < 3u; ++h)
            if (head+h < nh)
#pragma unroll
                for (uint32_t d = 0; d < 4; ++d) lo4[(wave * kMaxLocalHeads + head + h) * kHeadDim + l * 4u + d] = acc[h][d];
    }
    __syncthreads();
    for (uint32_t i = tid; i < nh * kHeadDim; i += 256u) {
        const uint32_t h = i / kHeadDim, d = i % kHeadDim;
        float o = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < 4; ++w) o += lo4[(w * kMaxLocalHeads + h) * kHeadDim + d];
        a.part[(size_t(t) * a.nchunk + c) * nh * kHeadDim + i] = o;
    }
    if (tid < nh) { stat[tid * 2u] = lm[tid]; stat[tid * 2u + 1u] = lsum[tid]; }
}


static_assert(kLaneChunkLds == kChunkPartial * 4u);
extern "C" __global__ __launch_bounds__(256, 6) void vj_m5n_attn_chunk_lanes(const AttnChunkLanesKA) {
    extern __shared__ __attribute__((aligned(16))) uint8_t lds[];  // kLaneChunkLds bytes
    const auto* k = VJ_KERNARG(AttnChunkLanesKA);
    m5n::AttnChunkArgs a = *(const m5n::AttnChunkArgs*)&k->a;
    const RowAt r = row_at(*(const LaneRows*)&k->rows, blockIdx.x);
    a.kv += size_t(r.lane) * k->rows.lane_rows * m5n::kKvRow;
    a.pos = r.pos - blockIdx.x;
#ifdef M5N_V4
    attn_chunk_wide<false, 1u>(a, make_uint3(blockIdx.x, blockIdx.y, 0u), reinterpret_cast<float*>(lds), k->v4);
#else
    attn_chunk_wide<false, 2u>(a, make_uint3(blockIdx.x, blockIdx.y, k->a.pos==1), reinterpret_cast<float*>(lds), nullptr);
#endif
}
#elif M5N_WIDE_PART == 5
extern "C" __global__ __launch_bounds__(256) void vj_m5n_attn_merge_lanes(const AttnMergeLanesKA) {  // grid (nh, M)
    const auto* k = VJ_KERNARG(AttnMergeLanesKA);
    AttnMergeQ8KA a = *(const AttnMergeQ8KA*)&k->a;
    a.a.pos = row_at(*(const LaneRows*)&k->rows, blockIdx.y).pos - blockIdx.y;
    attn_merge_wg(a.a, make_uint3(blockIdx.x, blockIdx.y, 0u));
    const size_t at = (size_t(blockIdx.y) * a.a.nh + blockIdx.x) * m5n::kHeadDim + threadIdx.x;
    fastm::store_q8_lane(a.a.out[at], a.xq + at, (threadIdx.x & 31u) == 0u ? a.xd + (at >> 5) : nullptr);
}
#elif M5N_WIDE_PART != 6 && M5N_WIDE_PART != 7
#error Select M5N_WIDE_PART 1..7
#endif

#if M5N_WIDE_PART == 6
// Exact coarse-to-fine selection. Each 4096-token slab votes for the
// next radix digit. Reuse its histogram space for ordered tie offsets.
extern "C" __global__ __launch_bounds__(256,6) void vj_m5n_radix_slab(const IdxSelectLanesKA) {
    const auto* k=VJ_KERNARG(IdxSelectLanesKA);
    const uint32_t t=blockIdx.x,i=threadIdx.x,slab=blockIdx.y;
    // Zero runs denotes contiguous prefill (up to 32 rows, no row table).
    const uint32_t pass=k->a.pos;
    const uint32_t n=1u+(k->rows.runs ? row_at(*(const LaneRows*)&k->rows,t).pos : k->rows.lane_rows+t);
    auto* hist=(uint32_t*)(k->a.score+size_t(k->rows.m)*k->a.nmax)+t*16896;
    auto* cut=hist+16384;
    auto* bins=hist+slab*256;
    const float* sc=k->a.score+size_t(t)*k->a.nmax;
    if(pass<4){
        __shared__ uint32_t votes[256];
        votes[i]=0;
        __syncthreads();
        const uint32_t shift=24-pass*8, prefix=pass?cut[0]:0;
#pragma unroll 4
        for(uint32_t j=0;j<4096;j+=256) {
            uint32_t at=slab*4096+j+i;
            if(at<n) {
                uint32_t key=f32_key(sc[at]);
                if(!pass || (key>>((shift+8)&31))==prefix) atomicAdd(&votes[(key>>shift)&255],1u);
            }
        }
        __syncthreads();
        bins[i]=votes[i];
        return;
    }
#ifdef M5N_TILE
    if(pass==4) {
        const uint32_t threshold=cut[0];
        uint32_t gt=0,eq=0;
#pragma unroll 4
        for(uint32_t j=0;j<4096;j+=256) {
            uint32_t at=slab*4096+j+i;
            if(at<n) {
                uint32_t key=f32_key(sc[at]);
                gt+=key>threshold;
                eq+=key==threshold;
            }
        }
        __shared__ uint32_t sums[2][256];
        uint32_t all;
        scan256(eq,sums,all);
        if(!i)bins[1]=all;
        __syncthreads();
        scan256(gt,sums,all);
        if(!i)bins[0]=all;
        return;
    }
#endif
    const uint32_t first=4096*slab+16*i, threshold=cut[0];
    uint32_t greater=0,equal=0;
#pragma unroll 4
    for(uint32_t j=0;j<16;++j) if(first+j<n){
        uint32_t key=f32_key(sc[first+j]);
        greater|=uint32_t(key>threshold)<<j;
        equal|=uint32_t(key==threshold)<<j;
    }
    __shared__ uint32_t buf[2][256];
    uint32_t all;
    uint32_t eq=__popc(equal),gt=__popc(greater);
    uint32_t earlier=scan256(eq,buf,all)-eq;
    if(pass==4 && !i)bins[1]=all;
    __syncthreads();
    if(pass==4) {
        scan256(gt,buf,all);
        if(!i)bins[0]=all;
        return;
    }
    const uint32_t quota=bins[1];
    uint32_t keep=quota>earlier?min(eq,quota-earlier):0;
    uint32_t out=bins[0]+scan256(gt+keep,buf,all)-(gt+keep);
    for(uint32_t bits=greater|equal;bits;bits&=bits-1){
        const unsigned bit=__ffs(bits)-1;
        if(equal&(1u<<bit)){if(!keep)continue;--keep;}
        k->a.sel[size_t(t)*kAttnTopk+out++]=first+bit;
    }
}
extern "C" __global__ __launch_bounds__(256,6) void vj_m5n_radix_merge(const IdxSelectLanesKA) {
    const auto* k=VJ_KERNARG(IdxSelectLanesKA);
    const uint32_t t=blockIdx.x,i=threadIdx.x,pass=k->a.pos;
    auto* hist=(uint32_t*)(k->a.score+size_t(k->rows.m)*k->a.nmax)+t*16896;
    auto* cut=hist+16384;
    const uint32_t want=pass?cut[1]:k->a.topk;
    __shared__ uint32_t buf[2][256];
    uint32_t all;
    if(pass<4){
        uint32_t count=0;
#pragma unroll 8
        for(int j=0;j<64;++j) count+=hist[256*j+255-i];
        const uint32_t prefix=pass?cut[0]:0;
        uint32_t upto=scan256(count,buf,all);
        if(upto>=want && upto-count<want){
            cut[0]=prefix*256+255-i;
            cut[1]=want-(upto-count);
        }
    } else {
        const uint32_t eq=i<64?hist[256*i+1]:0,gt=i<64?hist[256*i]:0;
        const uint32_t prev=scan256(eq,buf,all)-eq;
        const uint32_t keep=want>prev?min(eq,want-prev):0;
        __syncthreads();
        const uint32_t offset=scan256(gt+keep,buf,all)-(gt+keep);
        if(i<64){hist[256*i]=offset;hist[256*i+1]=keep;}
    }
}
#elif M5N_WIDE_PART == 7
// One anchor per eight-token block, then score all keys of the
// highest-ranked blocks. Keep the final partial block causal.
extern "C" __global__ __launch_bounds__(64) void vj_m5n_block_score(const IdxScoreLanesKA) {
    const auto* k=VJ_KERNARG(IdxScoreLanesKA);
    auto a=*(const m5n::IdxScoreArgs*)&k->a;
    const unsigned t=blockIdx.x, j=blockIdx.y*64+M5N_LANE;
    const RowAt r=k->rows.runs ? row_at(*(const LaneRows*)&k->rows,t) : RowAt{k->rows.lane_rows+t,0};
    const auto* blocks=(const uint32_t*)(a.score+size_t(k->rows.m)*32768);
    const uint32_t key=a.pos ? 8*blocks[t*2048+(j>>3)]+(j&7) : 8*j;
    const uint32_t addr=key<=r.pos ? key : 0;
    a.ikey+=size_t(r.lane)*k->rows.lane_rows*m5n::kIkeyRow;
    a.pos=a.nmax-1-t;
    idx_score_wg(a,make_uint3(t,blockIdx.y,0),addr);
    if(key>r.pos)a.score[t*a.nmax+j]=-__int_as_float(0x7f800000);
}
extern "C" __global__ __launch_bounds__(256) void vj_m5n_block_remap(const IdxSelectArgs) {
    const auto* k=VJ_KERNARG(IdxSelectArgs);
    const unsigned t=blockIdx.x, j=blockIdx.y*256+threadIdx.x;
    auto& x=k->sel[t*2048+j];
    x=8*((const uint32_t*)k->score)[t*2048+(x>>3)]+(x&7);
}
#endif
