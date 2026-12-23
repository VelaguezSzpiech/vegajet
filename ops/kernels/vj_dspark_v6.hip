// SPDX-License-Identifier: AGPL-3.0-only
// Full-width DSpark: unchanged V2 WOA and V3 OB kernarg images.
#include "vj_dspark_v4.hiph"
namespace vjdsparkv6 {
using namespace vjdsparkv3;

// Keep the V5 cached pair layout through the LDS exchange. Two producer
// waves sweep consecutive qwords; consumers take two adjacent pairs.
V3_DEV U4 unpack(uint64_t a, uint64_t b) {
    return U4{unsigned(a),unsigned(a>>32),unsigned(b),unsigned(b>>32)};
}
V3_DEV U4 weight(uint64_t va, unsigned k) {
    return unpack(raw_b64(va,16*k),raw_b64(va+8,16*k));
}

// One wave per output, one shared activation per wave. Keep the fifth
// query in the cache path rather than exceeding 8 KiB of LDS.
V4_ENTRY void vj_dspark_v6_woa(VjDsparkWoa a) {
    constexpr unsigned stride = 8*128;
    const unsigned i = threadIdx.x, l = i&63, g = blockIdx.y;
    const unsigned row = g*1024 + blockIdx.x*4 + i/64;
    const auto scales = a.weights + 16ull*stride*1024;
    __shared__ U4 low[256], high[256];
    float acc[5] = {};
#pragma unroll 1
    for (unsigned b=l; b<128; b+=64) {
        const unsigned k = g*128+b, wb = row*128+b;
        const auto src = a.x[i/64];
        __syncthreads();
        const auto w = weight(a.weights,wb);
        const float sc = w4_f16_to_f32(raw_b16(scales,2*wb));
        low[i] = weight(src,k);
        high[i] = weight(src,k+stride);
        __syncthreads();
#pragma unroll
        for (unsigned t=0; t<5; ++t) {
            const auto lo = t<4 ? low[64*t+l] : weight(a.x[4],k);
            const auto hi = t<4 ? high[64*t+l] : weight(a.x[4],k+stride);
            const auto m = meta_at_v3(a.x[t]+32*stride,k);
            int p = w4_dot_word(w.x,lo.x,lo.y,0);
            p = w4_dot_word(w.y,lo.z,lo.w,p);
            p = w4_dot_word(w.z,hi.x,hi.y,p);
            p = w4_dot_word(w.w,hi.z,hi.w,p);
            acc[t] = fmaf(float(p-m.sum),sc*m.scale,acc[t]);
            w4_sched_fence();
        }
    }
#pragma unroll
    for (unsigned t=0; t<5; ++t) {
        const float z = sum32(acc[t]+__shfl_xor(acc[t],32,64));
        if (!l) at<float>(a.y[t])[row] = z;
    }
    w4_drain_all();
}

// No tail checks or query dispatch in the K loop. Each epilogue lane owns
// one stream of one row. One WG barrier protects all in-place residuals.
V4_ENTRY void vj_dspark_v6_ob(ObHcPostV3Args a) {
    const unsigned i = threadIdx.x, l = i&31, sub = i/32;
    const unsigned row = blockIdx.x*8 + sub;
    __shared__ uint64_t x[5][128];
    __shared__ float xs[5][64], tile[5][8];
    float acc[5] = {};
#pragma unroll 1
    for (unsigned b=0; b<256; b+=64) {
        const unsigned wb = row*256+b+l;
        __syncthreads();
        const auto w0 = weight(a.w,wb), w1 = weight(a.w,wb+32);
        const float d0 = w4_f16_to_f32(raw_b16(a.ws,2*wb));
        const float d1 = w4_f16_to_f32(raw_b16(a.ws,2*(wb+32)));
        if (i<128) {
            uint64_t v[5];
#pragma unroll
            for (unsigned t=0; t<5; ++t) v[t] = raw_b64(a.row[t].x,16*b+8*i);
            w4_sched_fence();
#pragma unroll
            for (unsigned t=0; t<5; ++t) x[t][i] = v[t];
        } else if (i<192) {
#pragma unroll
            for (unsigned t=0; t<5; ++t) xs[t][i-128] = scale_at_v3(a.row[t].xs,b+i-128);
        }
        __syncthreads();
#pragma unroll
        for (unsigned t=0; t<5; ++t) {
            const auto v = unpack(x[t][2*l],x[t][2*l+1]);
            const auto u = unpack(x[t][64+2*l],x[t][65+2*l]);
            acc[t] = fmaf(float(dot8x4_v3(w0,v)),d0*xs[t][l],acc[t]);
            acc[t] = fmaf(float(dot8x4_v3(w1,u)),d1*xs[t][l+32],acc[t]);
        }
    }
#pragma unroll
    for (unsigned t=0; t<5; ++t) {
        const float z = sum32(acc[t]);
        if (!l) tile[t][sub] = z;
    }
    __syncthreads();
    const unsigned j = l/8, col = blockIdx.x*8 + l%8;
    float r = 0.f;
    uint64_t res = 0;
    if (sub<5) {
        // Select scalar kernarg bases, not an indirect record load.
        uint64_t comb = 0, post = 0;
#pragma unroll
        for (unsigned t=0; t<5; ++t) if (sub==t) {
            res = a.row[t].res;
            comb = a.row[t].comb;
            post = a.row[t].post;
        }
        const auto in = at<const float>(res)+col;
        const auto c = at<const float>(comb)+j;
        const float p = at<const float>(post)[j];
        float z = c[0]*in[0] + c[4]*in[5120];
        z += c[8]*in[10240];
        z += c[12]*in[15360];
        r = p*tile[sub][l%8]+z;
    }
    __syncthreads();
    if (sub<5) at<float>(res)[col+j*5120] = r;
    w4_drain_all();
}
} // namespace vjdsparkv6
