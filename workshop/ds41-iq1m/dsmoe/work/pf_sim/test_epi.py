src = open('q5k_v2.hip').read()
old = """    const unsigned step = a.y_stride;
    const uint64_t y_row0 = a.y + (uint64_t(blockIdx.y) * K * step + uint64_t(z) * a.gy + row0) * 4ull;
    __shared__ float lds_sum[(VJ_TG_SUM_LDS ? VJ_TG_SUM_LDS : 1) * VJ_TG_THREADS];
    Even<VJ_TG_XS * 4> x{a.x + uint64_t(blockIdx.y) * K * VJ_TG_XS * 4 + uint64_t(z) * a.gx * 4};
    float s[K];
#if VJ_TG_USE_SRD
    const uint64_t w_base = a.w + (uint64_t(z) * a.rows + row0) * uint64_t(row_bytes);
    const Srd w_srd = make_srd(w_base, n_rows * row_bytes);
    const unsigned lane_off = __umul24(t < n_rows ? t : 0u, row_bytes);
    product_q5k_v2(w_srd, lane_off, blocks, x, lds_sum, t, s);
#else
    const unsigned safe = t < n_rows ? (row0 + t) : 0u;
    const uint64_t w_ptr = a.w + (uint64_t(z) * a.rows + safe) * uint64_t(row_bytes);
    product_q5k_v2(w_ptr, blocks, x, lds_sum, t, s);
#endif
    if (t >= n_rows) return;
    auto* y = reinterpret_cast<float GL*>(y_row0) + t;
    #pragma unroll
    for (unsigned k = 0; k < K; ++k) y[k * step] = s[k];"""

new = """    const unsigned step = a.y_stride;
    const uint64_t y_row0 = a.y + (uint64_t(blockIdx.y) * K * step + uint64_t(z) * a.gy + row0) * 4ull;
    __shared__ uint32_t lds_raw[(VJ_TG_SUM_LDS ? VJ_TG_SUM_LDS : 1) * VJ_TG_THREADS + 4];
    float* lds_sum = reinterpret_cast<float*>(lds_raw);
    uint32_t* lds_epi = lds_raw + (VJ_TG_SUM_LDS ? VJ_TG_SUM_LDS : 1) * VJ_TG_THREADS;
    if (t < 4) {
        const uint32_t v = (t == 0) ? uint32_t(y_row0) : (t == 1) ? uint32_t(y_row0 >> 32) : (t == 2) ? step : n_rows;
        lds_epi[t] = v;
    }
    Even<VJ_TG_XS * 4> x{a.x + uint64_t(blockIdx.y) * K * VJ_TG_XS * 4 + uint64_t(z) * a.gx * 4};
    float s[K];
    const uint64_t w_base = a.w + (uint64_t(z) * a.rows + row0) * uint64_t(row_bytes);
    const Srd w_srd = make_srd(w_base, n_rows * row_bytes);
    const unsigned lane_off = __umul24(t < n_rows ? t : 0u, row_bytes);
    product_q5k_v2(w_srd, lane_off, blocks, x, lds_sum, t, s);
    const unsigned rem = __builtin_amdgcn_readfirstlane(lds_epi[3]);
    if (t >= rem) return;
    const uint32_t ylo = __builtin_amdgcn_readfirstlane(lds_epi[0]);
    const uint32_t yhi = __builtin_amdgcn_readfirstlane(lds_epi[1]);
    const unsigned stp = __builtin_amdgcn_readfirstlane(lds_epi[2]);
    auto* y = reinterpret_cast<float GL*>(uint64_t(ylo) | (uint64_t(yhi) << 32)) + t;
    #pragma unroll
    for (unsigned k = 0; k < K; ++k) y[k * stp] = s[k];"""
assert old in src
open('q5k_v6.hip', 'w').write(src.replace(old, new))
