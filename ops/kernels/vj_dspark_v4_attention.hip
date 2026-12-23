// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_dspark_v4.hiph"
namespace vjdsparkv4 {
using namespace vjdsparkv3;
// One WG per (head,query). The two upper levels of V3's dot tree now
// cross waves. Double-buffer the exchange, not the entire decoded KV.
// query.out names the private WO-A packed image, not the dead FP32 tile.
V4_ENTRY void vj_dspark_v4_attention(AttentionBatchV3Args a) {
    const unsigned i = threadIdx.x, l = i & 63, h = blockIdx.x, t = blockIdx.y;
    const auto q = at<const float>(a.query[t].q) + h * 512;
    const float x = q[i];
    float y = q[i+256];
    const float angle = float(a.pos+1+t) * at<const float>(a.rope_table)[l/2];
    float sp, cp;
    vj_csa::sincosf_local(angle, &sp, &cp);
    if (i >= 192) {
        const float u = w4_xor_f<1>(y), s = a.rope_sign_q < 0 ? -sp : sp;
        y = l & 1 ? u*s + y*cp : y*cp - u*s;
    }
    float m = at<const float>(a.sinks)[h], den = 1.f, ox = 0.f, oy = 0.f;
    __shared__ float lut[256], dot[2][256], out[512];
    lut[i] = vjdsparkv3::half(uint16_t(((i & 128) << 8) | ((i & 127) << 7)));
    __syncthreads();
    const unsigned count = a.pos < 127 ? a.pos+1 : 128;
    const unsigned total = count + a.block_rows;
    unsigned c0, c1, e0, e1;
    auto fetch = [&](uint64_t va) {
        auto p = at<const uint8_t>(va);
        c0 = p[i]; c1 = p[i+256]; e0 = p[512+i/32]; e1 = p[520+i/32];
    };
    fetch(a.window);
    uint64_t next = a.window;
#pragma unroll 1
    for (unsigned j = 0; j < total; ++j) {
        const float k = lut[c0]*decode_scale(e0), v = lut[c1]*decode_scale(e1);
        next = j+1 == count ? a.block : next+528;
        if (j+1 < total) fetch(next);
        auto d = dot[j&1];
        d[i] = x*k + y*v;
        __syncthreads();
        float z = (d[l]+d[l+128]) + (d[l+64]+d[l+192]);
        z = sum32(z + wave_xor32(z,(l^32)*4));
        const float score = z*a.scale, top = fmaxf(m,score);
        const float b = v3_exp(m-top), p = v3_exp(score-top);
        den = den*b + p;
        ox = ox*b + k*p; oy = oy*b + v*p;
        m = top;
    }
    out[i] = ox/den;
    y = oy/den;
    if (i >= 192) {
        const float u = w4_xor_f<1>(y), s = a.rope_sign_o < 0 ? -sp : sp;
        y = l & 1 ? u*s + y*cp : y*cp - u*s;
    }
    out[i+256] = y;
    __syncthreads();
    __shared__ uint32_t codes[8*16];
    __shared__ float sc[16];
    __shared__ int sums[16];
    w4_stage<16>(out, 0, 16, codes, sc, sums);
    __syncthreads();
    if (i < 16) {
        const unsigned n = a.heads*16, b = h*16+i;
        auto dst = at<uint4>(a.query[t].out);
        dst[b] = {codes[i],codes[i+16],codes[i+32],codes[i+48]};
        dst[b+n] = {codes[i+64],codes[i+80],codes[i+96],codes[i+112]};
        at<MetaV3>(a.query[t].out + 32ull*n)[b] = {sc[i],sums[i]};
    }
    w4_drain_all();
}
} // namespace vjdsparkv4
