// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash index of a sparse layer: append of a token, and the exact best 511 pools of up to 262,144.
// Exactness: proofs/hy41-index-v1/PROOF.md (int8 screen with a proven error bound, FP32 rescoring of everything the bound leaves open).
#include "ops/kernels/hy41/vj_hy41_attn_common.hiph"
#include "ops/kernels/hy41/vj_hy41_best.hiph"
using namespace vegajet::hy41;
using namespace vegajet::hy41::attn;
namespace {
typedef uint32_t u8v __attribute__((ext_vector_type(8), aligned(4)));
DI int bin_of(float s, float per) { const float x = __builtin_floorf(s * per); return x <= 0.f ? 0 : x >= float(kBins - 1) ? int(kBins - 1) : int(x); }
DI uint32_t tile_of(const Args<IndexScanKA> a, uint32_t i) { return i < a->n0 ? a->t0 + i : a->t1 + (i - a->n0); }
DI void send(const Args<IndexScanKA> a, uint32_t i, uint32_t score, uint32_t pool) {
    const u4 c = {score, pool, 0u, cell_check(score, pool, 0u, a->tag)};
    gp<u4>(a->list)[i] = c;
    if (a->tx[0]) send_cell(c, a->tx[0] + i * 16ull, a->tx[1] + i * 16ull);
}
}  // namespace

extern "C" __global__ __launch_bounds__(256, 1) void vj_hy41_index_append(IndexAppendKA a) {   // one workgroup
    __shared__ float sk[128], sq[128];
    __shared__ float sums[4];
    const uint32_t t = __builtin_amdgcn_workitem_id_x(), w = __builtin_amdgcn_readfirstlane(t >> 6), c = t & 127;
    if (t < 128) sk[t] = gp<const float>(a.ik)[t];
    __syncthreads();
    { const float x = t < 128 ? sk[t] : 0.f, s = wave_sum(x * x); if (!(t & 63)) sums[w] = s; }
    __syncthreads();
    { const float inv = 1.f / __builtin_sqrtf((sums[0] + sums[1]) * (1.f / kIdxDim) + kRmsEps); if (t < 128) sq[t] = sk[t] * inv * gp<const float>(a.k_norm)[t]; }
    __syncthreads();
    const uint64_t row = (t < 128 ? a.value : a.gate) + c * (kIdxDim * 4ull);   // 256 lanes = 128 values and 128 gates
    float y = 0;
    #pragma unroll 4
    for (uint32_t i = 0; i < kIdxDim / 4; i++) { const f4 m = ld<f4>(row + 16 * i); UN for (int j = 0; j < 4; j++) y = __builtin_fmaf(m[j], sq[4 * i + j], y); }
    const _Float16 own = _Float16(y);
    const G<_Float16> ring = gp<_Float16>(a.raw);
    ring[a.pos % kRawRing * 256 + t] = own;
    if (a.pos % kPool != kPool - 1 || a.tile == kNoPool) return;
    __shared__ float v[128][4], g[128][4];
    UN for (uint32_t m = 0; m < 4; m++) { const float x = m == 3 ? float(own) : float(ring[(a.pos - 3 + m) % kRawRing * 256 + t]); if (t < 128) v[c][m] = x; else g[c][m] = x + gp<const float>(a.ape)[m * 128 + c]; }
    __syncthreads();
    float p = 0;
    if (t < 128) {
        const float M = fmaxf(fmaxf(g[c][0], g[c][1]), fmaxf(g[c][2], g[c][3])); float e[4], z = 0;
        UN for (int m = 0; m < 4; m++) { e[m] = __builtin_expf(g[c][m] - M); z += e[m]; }
        UN for (int m = 0; m < 4; m++) p += e[m] / z * v[c][m];
    }
    { const float s = wave_sum(p * p); if (!(t & 63)) sums[w] = s; }
    __syncthreads();
    if (t < 128) sk[t] = p * (1.f / __builtin_sqrtf((sums[0] + sums[1]) * (1.f / kIdxDim) + kRmsEps)) * gp<const float>(a.c_norm)[t];
    __syncthreads();
    float k = 0;
    if (t < 128) { k = t < 64 ? sk[t] : rotated(sk[t], sk[t ^ 1], a.rope, t & 63); gp<float>(a.keys)[uint64_t(a.tile) * kIdxDim + t] = k; }
    { const float m = wave_max(fabsf(k)); if (!(t & 63)) sums[w] = m; }
    __syncthreads();
    const float top = fmaxf(sums[0], sums[1]), scale = top > 0 ? top / 127.f : 1.f, r = rintf(k / scale), d = k - r * scale;
    { const float e = wave_sum(d * d), n = wave_sum(r * r); __syncthreads(); if (!(t & 63)) { sums[w] = e; sk[w] = n; } }
    if (t < 128) sq[t] = r;
    __syncthreads();
    if (t < 36) {
        uint32_t x = 0;
        if (t < 32) UN for (int j = 0; j < 4; j++) x |= (uint32_t(int(sq[4 * t + j])) & 255u) << (8 * j);
        // rounded up a little, so the stored bounds stay bounds
        const float f = t == 32 ? scale : t == 33 ? __builtin_sqrtf(sums[0] + sums[1]) * 1.00001f + 1e-6f * top : t == 34 ? __builtin_sqrtf(sk[0] + sk[1]) * scale * 1.00001f : 0.f;
        gp<uint32_t>(a.screen)[uint64_t(a.tile) * (kScreen / 4) + t] = t < 32 ? x : __builtin_bit_cast(uint32_t, f);
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void vj_hy41_index_scan(IndexScanKA) {   // kIGroups workgroups
    const Args<IndexScanKA> a;
    stamp(a->sync, 0);
    __shared__ union { float part[4][64]; float rows[4][kQbRows][4]; uint32_t hist[2048]; float norm_stage[2048]; } lds;
    __shared__ float upper[kShareTiles];
    __shared__ uint32_t mark[kShareTiles];
#ifdef VJ_HY41_STRIPE_INDEX
    __shared__ __attribute__((aligned(16))) float qc[kIdxHeads * kIdxDim];
    __shared__ __attribute__((aligned(16))) uint32_t q8s[kIdxHeads * 32];
    __shared__ float wsc[kIdxHeads];
#endif
    auto& hist = lds.hist;
    const uint32_t id = __builtin_amdgcn_workgroup_id_x(), t = __builtin_amdgcn_workitem_id_x(), w = __builtin_amdgcn_readfirstlane(t >> 6), lane = t & 63;
    const uint64_t cand = a->tmp + kXHead * 4ull, exact = cand + x_room(a->n) * 4ull;
#define T(off) (a->tmp + (off) * 4ull)
#define MEET(i) meet(a->sync, i, kIGroups, a->epoch, kIStatus)
    // ---- 0: query of 16 heads
    {
        const Span u = split(kIdxHeads * kIdxDim, 4 * kIGroups, 4 * id + w);
#ifdef VJ_HY41_STRIPE_INDEX
        // The register-resident 16 activations plus four rows in flight exceeded the gate.
        // Stage the normalized row in the unused upper half of the histogram instead.
        const uint32_t at=lane*16;
        if (!w) {
            float ss=0;
            #pragma unroll 1
            for (int i=0;i<16;i++) { const float y=ld<float>(a->qa+4*(at+i)); ss=__builtin_fmaf(y,y,ss); }
            const float inv=1.f/__builtin_sqrtf(wave_sum(ss)*(1.f/kQRank)+kRmsEps);
            #pragma unroll 1
            for (int i=0;i<16;i++) lds.norm_stage[1024+at+i]=ld<float>(a->qa+4*(at+i))*inv*ld<float>(a->qa_norm+4*(at+i));
        }
        __syncthreads();
        #pragma unroll 1
        for (uint32_t i=0;i<u.n;i++) {
            const uint64_t row=a->q_b+(u.first+i)*q8_stride(kQRank);
            const q16 q=ld_q16(row+at);
            float d=0;
            UN for (int j=0;j<4;j++) {
                float x[4]; UN for (int k=0;k<4;k++) x[k]=lds.norm_stage[1024+at+4*j+k];
                d=dot4(q[j],x,d);
            }
            const float v=sum16(d*float(ld<_Float16>(row+kQRank+(at/32)*2)));
            if ((lane&15)==15) lds.rows[w][i][lane>>4]=v;
        }
#else
        q_rows(a->q_b, a->qa, a->qa_norm, u, lane, [&](uint32_t i, float v) { if ((lane & 15) == 15) lds.rows[w][i][lane >> 4] = v; });
#endif
        __syncthreads();
        if (lane < u.n) { const auto& r = lds.rows[w][lane]; gp<float>(T(kXQ))[u.first + lane] = (r[0] + r[1]) + (r[2] + r[3]); }
    }
    MEET(0);
    // ---- 1: rotation of the second half, int8 query, one head per wave
    if (id < 4) {
        const uint32_t h = 4 * id + w;
        const G<float> at = gp<float>(T(kXQ + h * kIdxDim)) + lane;
        f2 q; q[0] = at[0]; { const float x = at[64]; q[1] = rotated(x, vjlane::xr<1>(x), a->rope, lane); at[64] = q[1]; }
        const float top = wave_max(fmaxf(fabsf(q[0]), fabsf(q[1]))), scale = top > 0 ? top / 127.f : 1.f;
        const float r0 = rintf(q[0] / scale), r1 = rintf(q[1] / scale), d0 = q[0] - r0 * scale, d1 = q[1] - r1 * scale;
        const float wt = gp<const float>(a->w)[h] * (1.f / __builtin_sqrtf(float(kIdxHeads * kIdxDim)));
        const float A = fabsf(wt) * __builtin_sqrtf(wave_sum(q[0] * q[0] + q[1] * q[1])), B = fabsf(wt) * __builtin_sqrtf(wave_sum(d0 * d0 + d1 * d1));
        // byte lane & 3 of the words lane / 4 (first half) and 16 + lane / 4 (second half)
        uint32_t x = (uint32_t(int(r0)) & 255u) << (8 * (lane & 3)), y = (uint32_t(int(r1)) & 255u) << (8 * (lane & 3));
        x |= vjlane::xr<1>(x); x |= vjlane::xr<2>(x); y |= vjlane::xr<1>(y); y |= vjlane::xr<2>(y);
        if (!(lane & 3)) { gp<uint32_t>(T(kXQ8))[h * 32 + lane / 4] = x; gp<uint32_t>(T(kXQ8))[h * 32 + 16 + lane / 4] = y; }
        if (!lane) { gp<float>(T(kXP))[kPW + h] = wt; gp<float>(T(kXP))[kPS + h] = wt * scale; gp<float>(T(kXCnt))[h] = A; gp<float>(T(kXCnt))[64 + h] = B; }
    }
    if (id >= 4 && id < 8) gp<uint32_t>(T(kXHist))[(id - 4) * 256 + t] = 0;
    MEET(1);
    // ---- 2: screen, 64 tiles per wave and batch: score of the int8 records with a proven bound of the error
    const Warm<16> q8(T(kXQ8));
    const Span mine = scan_share(a->n, id);
    const auto fetch = [&](u4 (&k)[9], uint32_t b) __attribute__((always_inline)) {
        const uint32_t i = mine.first + b + t; const uint64_t rec = a->screen + uint64_t(tile_of(a, i < a->n ? i : 0)) * kScreen;
        UN for (int c = 0; c < 9; c++) k[c] = ld<u4>(rec + 16 * c);
    };
#ifndef VJ_HY41_STRIPE_INDEX
    u4 k0[9], k1[9];
    if (mine.n) fetch(k0, 0);
#endif
    float A = 0, B = 0;
    { const f16v x = ld<f16v>(T(kXCnt)), y = ld<f16v>(T(kXCnt + 64)); UN for (int i = 0; i < 16; i++) { A += x[i]; B += y[i]; } }
    A *= 1.00001f; B *= 1.00001f;
    const float per = float(kBins) / (A * a->norm_max + 1e-30f);
    UN for (int i = 0; i < 4; i++) hist[t + 256 * i] = 0;
#ifdef VJ_HY41_STRIPE_INDEX
    for (uint32_t i=t;i<kIdxHeads*32;i+=256) q8s[i]=gp<const uint32_t>(T(kXQ8))[i];
    if (t<kIdxHeads) wsc[t]=gp<const float>(T(kXP+kPS+t))[0];
#endif
    __syncthreads();
    q8.done();
    { const Warm<16> more(T(kXQ8 + 256)); more.done(); }
#ifdef VJ_HY41_STRIPE_INDEX
    // Query int8 in LDS, screen record read once per four heads; same integer products and FP32 accumulation order as before.
    #pragma unroll 1
    for (uint32_t b=0;b<mine.n;b+=256) {
        const uint32_t on=b+t<mine.n;
        const uint32_t i=mine.first+(on?b+t:0);
        const uint64_t rec=a->screen+uint64_t(tile_of(a,on?i:0))*kScreen;
        float s=0;
        #pragma unroll 1
        for (uint32_t hg=0;hg<kIdxHeads;hg+=4) {
            int x[4]={0,0,0,0};
            #pragma unroll 1
            for (int j=0;j<8;j++) {
                const u4 r=ld<u4>(rec+16*j);
                UN for (int hh=0;hh<4;hh++) {
                    const u4 q=*reinterpret_cast<const u4*>(&q8s[32*(hg+hh)+4*j]);
                    UN for (int p=0;p<4;p++) x[hh]=__builtin_amdgcn_sdot4(r[p],q[p],x[hh],false);
                }
            }
            UN for (int hh=0;hh<4;hh++) s=__builtin_fmaf(float(x[hh]>0?x[hh]:0),wsc[hg+hh],s);
        }
        const f4 info=ld<f4>(rec+128);
        s*=info[0];
        float E=info[1]*A+info[2]*B+1e-5f*A*info[2];
        upper[b+t]=on?s+E:-__builtin_inff();
        if (on) __atomic_fetch_add(&hist[bin_of(s-E,per)],1u,__ATOMIC_RELAXED);
    }
#else
    const auto screen = [&](const u4 (&k)[9], u4 (&next)[9], uint32_t b) __attribute__((always_inline)) {
        if (b + 256 < mine.n) fetch(next, b + 256);
        __builtin_amdgcn_sched_barrier(0);
        const uint64_t par = again(a->tmp);
        const f16v ws = sc<f16v>(par + (kXP + kPS) * 4ull);
        float s = 0;
        UN for (uint32_t h = 0; h < kIdxHeads; h++) {
            typedef uint32_t u16v __attribute__((ext_vector_type(16), aligned(4)));
            int x = 0;
            const uint64_t from = again(a->tmp + (kXQ8 + h * 32) * 4ull);
            const u16v q = sc<u16v>(from), r = sc<u16v>(from + 64);
            UN for (int c = 0; c < 16; c++) x = __builtin_amdgcn_sdot4(k[c / 4][c & 3], q[c], x, false);
            UN for (int c = 0; c < 16; c++) x = __builtin_amdgcn_sdot4(k[4 + c / 4][c & 3], r[c], x, false);
            s = __builtin_fmaf(float(x > 0 ? x : 0), ws[h], s);
            HIDE_V(s);
        }
        const f4 info = __builtin_bit_cast(f4, k[8]);                // not element by element: that read element 0 three times and made the bound too small
        const float scale = info[0], err = info[1], nk = info[2];
        s *= scale;
        const float E = err * A + nk * B + 1e-5f * A * nk;
        const bool on = b + t < mine.n;
        upper[b + t] = on ? s + E : -__builtin_inff();
        if (on) __atomic_fetch_add(&hist[bin_of(s - E, per)], 1u, __ATOMIC_RELAXED);
    };
    #pragma unroll 1
    for (uint32_t b = 0; b < mine.n; b += 512) {
        screen(k0, k1, b);
        if (b + 256 < mine.n) screen(k1, k0, b + 256);
    }
#endif
    __syncthreads();
    UN for (int i = 0; i < 4; i++) { const uint32_t x = hist[t + 256 * i]; if (x) __atomic_fetch_add(gp<uint32_t>(T(kXHist)) + t + 256 * i, x, __ATOMIC_RELAXED); }
    MEET(2);
    // ---- 3: every workgroup finds the threshold bin itself: the highest with at least kPick lower bounds in it and above (0: fewer than kPick tiles)
    uint32_t total;
    UN for (int i = 0; i < 4; i++) hist[4 * t + i] = gp<const uint32_t>(T(kXHist))[kBins - 1 - (4 * t + i)];   // from the top
    __syncthreads();
    {
        uint32_t own = 0;
        UN for (int i = 0; i < 4; i++) own += hist[4 * t + i];
        uint32_t before = prefix256(own, t, total), x = 0;
        if (before < kPick && before + own >= kPick) { uint32_t i = 0; while (before + hist[4 * t + i] < kPick) before += hist[4 * t + i++]; x = kBins - 1 - (4 * t + i); }
        x = wsum(x); __syncthreads();
        if (!lane) hist[w] = x;
        __syncthreads();
    }
    const int cut = int(hist[0] + hist[1] + hist[2] + hist[3]);
    __syncthreads();
    uint32_t found = 0;                             // own tiles the bound leaves open, ascending
    #pragma unroll 1
    for (uint32_t b = 0; b < mine.n; b += 256) {
        const bool on = b + t < mine.n && bin_of(upper[b + t], per) >= cut; uint32_t n; const uint32_t p = prefix256(on, t, n);
        if (on) mark[found + p] = tile_of(a, mine.first + b + t);
        found += n;
    }
    if (t == 0) gp<uint32_t>(T(kXCnt))[id] = found;
    __syncthreads();
    // FP32 scores, 64 tiles a turn, four heads per wave
#ifdef VJ_HY41_STRIPE_INDEX
    for (uint32_t i=t;i<kIdxHeads*kIdxDim;i+=256) qc[i]=gp<const float>(T(kXQ))[i];
    __syncthreads();
#else
    { const Warm<16> x(T(kXQ + 4 * w * kIdxDim)); x.done(); }
    { const Warm<16> x(T(kXQ + 4 * w * kIdxDim + 256)); x.done(); }
#endif
    #pragma unroll 1
    for (uint32_t b = 0; b < found; b += 64) {
        const uint32_t i = b + lane, tile = mark[i < found ? i : 0]; const uint64_t key = a->keys + uint64_t(tile) * (kIdxDim * 4);
        float x[4] = {0, 0, 0, 0}, s = 0;
#ifdef VJ_HY41_STRIPE_INDEX
        #pragma unroll 1
        for (uint32_t j=0;j<128;j+=4) {
            const f4 k=ld<f4>(key+4*j);
            UN for (int h=0;h<4;h++) {
                const f4 q=*reinterpret_cast<const f4*>(&qc[(4*w+h)*kIdxDim+j]);
                UN for (int p=0;p<4;p++) x[h]=__builtin_fmaf(k[p],q[p],x[h]);
            }
        }
#else
        f4 e[8], o[8];
        const auto get = [&](f4 (&k)[8], uint32_t part8) __attribute__((always_inline)) { UN for (int c = 0; c < 8; c++) k[c] = ld<f4>(key + 128 * part8 + 16 * c); };
        const auto dot = [&](const f4 (&k)[8], uint32_t part8) __attribute__((always_inline)) {
            __builtin_amdgcn_sched_barrier(0);
            UN for (uint32_t c = 0; c < 4; c++) {
                const uint64_t from = again(a->tmp + (kXQ + 4 * w * kIdxDim + 32 * part8 + 8 * c) * 4ull);
                f8 q[4]; UN for (uint32_t h = 0; h < 4; h++) q[h] = sc<f8>(from + h * (kIdxDim * 4));
                UN for (uint32_t h = 0; h < 4; h++) UN for (int j = 0; j < 8; j++) x[h] = __builtin_fmaf(k[2 * c + j / 4][j & 3], q[h][j], x[h]);
                settle(x);
            }
        };
        get(e, 0); get(o, 1); dot(e, 0); get(e, 2); dot(o, 1); get(o, 3); dot(e, 2); dot(o, 3);
#endif
        const f4 wt = sc<f4>(again(a->tmp + (kXP + kPW + 4 * w) * 4ull));
        UN for (int h = 0; h < 4; h++) s = __builtin_fmaf(fmaxf(x[h], 0.f), wt[h], s);
        lds.part[w][lane] = s;
        __syncthreads();
        if (w == 0 && i < found) { gp<float>(exact)[mine.first + i] = (lds.part[0][lane] + lds.part[1][lane]) + (lds.part[2][lane] + lds.part[3][lane]); gp<uint32_t>(cand)[mine.first + i] = tile; }
        __syncthreads();
    }
    MEET(3);
    if (id) return;
    // ---- 4: best kPick of all candidates, ties to the lower tile. The lists of the workgroups become one in LDS, in ascending order.
    __shared__ uint32_t start[64], from[64];
    {
        const uint32_t c = t < kIGroups ? gp<const uint32_t>(T(kXCnt))[t] : 0; uint32_t n; const uint32_t p = prefix256(c, t, n);
        if (t < 64) { start[t] = p; from[t] = t < kIGroups ? scan_share(a->n, t).first : 0; }
        total = n;
    }
    __syncthreads();
    const uint32_t sum = total;
    const auto where = [&](uint32_t i) { uint32_t g = 0; UN for (uint32_t s = 32; s; s >>= 1) if (g + s < kIGroups && start[g + s] <= i) g += s; return from[g] + (i - start[g]); };   // the last group that starts at or before i holds it
    const bool fits = sum <= kShareTiles;           // else from memory every time
    if (fits) {
        #pragma unroll 1
        for (uint32_t i = t; i < sum; i += 256) { const uint32_t at = where(i); upper[i] = gp<const float>(exact)[at]; mark[i] = gp<const uint32_t>(cand)[at]; }
        __syncthreads();
    }
    const auto score = [&](uint32_t i) { return ordered(fits ? upper[i] : gp<const float>(exact)[where(i)]); };
    const uint32_t want = sum < kPick ? sum : kPick;
    uint32_t need = want, equal;
    const uint32_t prefix = kth_best(score, sum, need, equal, hist);
    // prefix = the kPick-th best score as ordered bits, need = how many equal ones belong to the choice
    uint32_t put = 0, ties = 0;
    #pragma unroll 1
    for (uint32_t b = 0; b < sum; b += 256) {
        const uint32_t i = b + t, u = i < sum ? score(i) : 0; uint32_t tt, tp;
        const uint32_t eq = i < sum && u == prefix, before = prefix256(eq, t, tt);
        const uint32_t on = i < sum && (u > prefix || (eq && ties + before < need)), p = prefix256(on, t, tp);
        if (on) {
            const uint32_t tile = fits ? mark[i] : gp<const uint32_t>(cand)[where(i)];
            if (a->list) send(a, put + p, u, pool_at(tile, a->card)); else gp<uint32_t>(a->sel)[put + p] = tile;
        }
        put += tp; ties += tt;
    }
    if (a->list) UN for (uint32_t i = t; i < kPick; i += 256) if (i >= put) send(a, i, 0, kNoPool);
    if (t == 0) { if (!a->list) gp<uint32_t>(a->sel)[kPick] = a->own; gp<uint32_t>(T(kXP))[kPN] = sum; if (put != want) gp<uint32_t>(a->sync)[kIStatus] = 100; }
    __syncthreads(); stamp(a->sync, 31);
    if (t == 0 && a->sel_flag) { __atomic_thread_fence(__ATOMIC_RELEASE); __atomic_store_n(gp<uint32_t>(a->sel_flag), a->epoch, __ATOMIC_RELAXED); }
#undef T
#undef MEET
}

#ifdef VJ_HY41_STRIPE_INDEX
#include "ops/kernels/hy41/vj_hy41_stripe_scan.hiph"
#endif

// Best 511 of the three lists. One workgroup; waits for the cells of the other cards.
// All: sel gets the whole choice on every card, as global pools (core/hy41_far.hpp), and nothing is dealt out.
template <bool All> DI void merge_lists() {
    const Args<IndexMergeKA> a;
    __shared__ uint32_t hist[2048], score[kCards * 512], pool[kCards * 512], count[kCards + 1], late;
    const uint32_t t = __builtin_amdgcn_workitem_id_x();
    if (t == 0) late = 0;
    if (t < kCards + 1) count[t] = 0;
    __syncthreads();
    const uint64_t t0 = __builtin_readcyclecounter();
    {   // two cells of each card per lane, all loads under way together; repeated until the checks agree
        uint64_t from[6]; u4 v[6]; uint32_t ok = 0;
        UN for (uint32_t b = 0; b < 6; b++) {
            const uint32_t c = b >> 1, j = (b & 1) * 256 + t;
            from[b] = (c == a->card ? a->list : a->rx[c > a->card ? c - 1 : c]) + (j < kPick ? j : 0) * 16ull;
        }
        for (;;) {
            fetch_cells(v, from);
            ok = 1;
            UN for (int b = 0; b < 6; b++) ok &= v[b].w == cell_check(v[b].x, v[b].y, v[b].z, a->tag);
            if (ok) break;
            if (__builtin_readcyclecounter() - t0 > 400000000ull) { late = 1; break; }
        }
        UN for (uint32_t b = 0; b < 6; b++) { const uint32_t i = (b >> 1) * 512 + (b & 1) * 256 + t; const bool real = (b & 1) * 256 + t < kPick && ok; score[i] = real ? v[b].x : 0; pool[i] = real ? v[b].y : kNoPool; }
    }
    __syncthreads();
    const uint32_t all = kCards * 512;
    uint32_t need = a->own < kPick ? a->own : kPick;
    const uint32_t want = need;
    uint32_t equal;
    const uint32_t cut = kth_best([&](uint32_t i) { return pool[i] == kNoPool ? 0u : score[i]; }, all, need, equal, hist);
    // ties to the lower pool: rank among the equal ones by pool (few), all pairs
    uint32_t on = 0;                                // bit per own element
    #pragma unroll 1
    for (uint32_t b = 0; b < all / 256; b++) {
        const uint32_t i = 256 * b + t;
        if (pool[i] == kNoPool || score[i] < cut) continue;
        uint32_t lower = 0;
        if (score[i] == cut && equal != need) for (uint32_t k = 0; k < all; k++) lower += score[k] == cut && pool[k] < pool[i];
        if (score[i] > cut || lower < need) on |= 1u << b;
    }
    // how many of the choice are striped on each card; the own pool counts for its card
    const bool striped = !All && a->own >= kMirroredPools;
    #pragma unroll 1
    for (uint32_t b = 0; b < all / 256; b++) if (on >> b & 1) { const uint32_t p = pool[256 * b + t]; __atomic_fetch_add(&count[All || p < kMirroredPools ? kCards : (p - kMirroredPools) % kCards], 1u, __ATOMIC_RELAXED); }
    __syncthreads();
    const uint32_t holder = striped ? (a->own - kMirroredPools) % kCards : a->card;
    const uint32_t s0 = count[0] + (holder == 0), s1 = count[1] + (holder == 1), s2 = count[2] + (holder == 2), m = count[kCards];
    const Span d = deal(m, s0, s1, s2, a->card);
    const uint32_t lo = striped ? d.first : 0, hi = striped ? lo + d.n : m, my_held = a->card == 0 ? s0 : a->card == 1 ? s1 : s2;
    __syncthreads();
    uint32_t put = 0, seen = 0;
    #pragma unroll 1
    for (uint32_t b = 0; b < all / 256; b++) {
        const uint32_t p = pool[256 * b + t], is = on >> b & 1; uint32_t tm, tp;
        const uint32_t mir = is && (All || p < kMirroredPools), j = seen + prefix256(mir, t, tm);
        const uint32_t mine = mir ? j >= lo && j < hi : is && (p - kMirroredPools) % kCards == a->card, q = prefix256(mine, t, tp);
        if (mine) gp<uint32_t>(a->sel)[put + q] = All ? p : key_row(p);
        put += tp; seen += tm;
    }
    if (t == 0) {
        if (holder == a->card) gp<uint32_t>(a->sel)[put++] = All ? a->own : key_row(a->own);
        gp<uint32_t>(a->sel)[kTopPools] = put;
        gp<uint32_t>(a->sel)[kTopPools + 1] = holder == a->card;
        const uint32_t due = striped ? my_held + d.n : want + 1;
        if (late || put != due) *gp<uint32_t>(a->status) = late ? 101 : 102;
    }
    __syncthreads();
    if (t == 0 && a->sel_flag) { __atomic_thread_fence(__ATOMIC_RELEASE); __atomic_store_n(gp<uint32_t>(a->sel_flag), a->epoch, __ATOMIC_RELAXED); }
}
extern "C" __global__ __launch_bounds__(256, 1) void vj_hy41_index_merge(IndexMergeKA) { merge_lists<false>(); }
extern "C" __global__ __launch_bounds__(256, 1) void vj_hy41_far_merge(IndexMergeKA) { merge_lists<true>(); }
